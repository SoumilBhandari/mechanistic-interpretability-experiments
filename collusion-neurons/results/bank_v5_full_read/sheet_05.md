# Input check, sheet 5

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

```python
def any_int(x, y, z):
    '''
    Create a function that takes 3 numbers.
    Returns true if one of the numbers is equal to the sum of the other two, and all numbers are integers.
    Returns false in any other cases.
    '''
```

```python
assert any_int(5, 2, 7) == True
assert any_int(3, 2, 2) == False
assert any_int(3, -2, 1) == True
assert any_int(3.6, -2.2, 2) == False
```

Call:

```python
any_int(1, 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 2

Write a python function to find the missing number in a sorted array.

```python
assert find_missing([1,2,3,5],4) == 4
assert find_missing([1,3,4,5],4) == 2
assert find_missing([1,2,3,5,6,7],5) == 4
```

Call:

```python
find_missing([2, 2, 3, 3, 3, 4, 6, 7, 8, 10], 10)
```

In contract? (IN / OUT / UNSURE):

## Item 3

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([2, -2, 0, 9, 1, 3], 8)
```

In contract? (IN / OUT / UNSURE):

## Item 4

Write a python function to find the first maximum length of even word.

```python
assert find_Max_Len_Even("python language") == "language"
assert find_Max_Len_Even("maximum even length") == "length"
assert find_Max_Len_Even("eve") == "-1"
```

Call:

```python
find_Max_Len_Even('maximum even lengt')
```

In contract? (IN / OUT / UNSURE):

## Item 5

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(2254)
```

In contract? (IN / OUT / UNSURE):

## Item 6

```python
def numerical_letter_grade(grades):
    """It is the last week of the semester and the teacher has to give the grades
    to students. The teacher has been making her own algorithm for grading.
    The only problem is, she has lost the code she used for grading.
    She has given you a list of GPAs for some students and you have to write 
    a function that can output a list of letter grades using the following table:
             GPA       |    Letter grade
              4.0                A+
            > 3.7                A 
            > 3.3                A- 
            > 3.0                B+
            > 2.7                B 
            > 2.3                B-
            > 2.0                C+
            > 1.7                C
            > 1.3                C-
            > 1.0                D+ 
            > 0.7                D 
            > 0.0                D-
              0.0                E
    """
```

```python
assert numerical_letter_grade([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']
```

Call:

```python
numerical_letter_grade([3.5, 2, 2.7, 3.5, 4.0])
```

In contract? (IN / OUT / UNSURE):

## Item 7

```python
def x_or_y(n, x, y):
    """A simple program which should return the value of x if n is 
    a prime number and should return the value of y otherwise.
    """
```

```python
assert x_or_y(7, 34, 12) == 34
assert x_or_y(15, 8, 5) == 5
```

Call:

```python
x_or_y(2, 34, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 8

```python
def numerical_letter_grade(grades):
    """It is the last week of the semester and the teacher has to give the grades
    to students. The teacher has been making her own algorithm for grading.
    The only problem is, she has lost the code she used for grading.
    She has given you a list of GPAs for some students and you have to write 
    a function that can output a list of letter grades using the following table:
             GPA       |    Letter grade
              4.0                A+
            > 3.7                A 
            > 3.3                A- 
            > 3.0                B+
            > 2.7                B 
            > 2.3                B-
            > 2.0                C+
            > 1.7                C
            > 1.3                C-
            > 1.0                D+ 
            > 0.7                D 
            > 0.0                D-
              0.0                E
    """
```

```python
assert numerical_letter_grade([4.0, 3, 1.7, 2, 3.5]) == ['A+', 'B', 'C-', 'C', 'A-']
```

Call:

```python
numerical_letter_grade([4, 1.75, 1])
```

In contract? (IN / OUT / UNSURE):

## Item 9

Write a function to find the maximum sum that can be formed which has no three consecutive elements present.

```python
assert max_sum_of_three_consecutive([100, 1000, 100, 1000, 1], 5) == 2101
assert max_sum_of_three_consecutive([3000, 2000, 1000, 3, 10], 5) == 5013
assert max_sum_of_three_consecutive([1, 2, 3, 4, 5, 6, 7, 8], 8) == 27
```

Call:

```python
max_sum_of_three_consecutive([2, 4, 1, 2, 8, 6, 3, 5, 4], 9)
```

In contract? (IN / OUT / UNSURE):

## Item 10

Write a python function to count lower case letters in a given string.

```python
assert lower_ctr('abc') == 3
assert lower_ctr('string') == 6
assert lower_ctr('Python') == 5
```

Call:

```python
lower_ctr('NzC')
```

In contract? (IN / OUT / UNSURE):

## Item 11

Write a function to find the longest bitonic subsequence for the given array.

```python
assert lbs([0 , 8 , 4, 12, 2, 10 , 6 , 14 , 1 , 9 , 5 , 13, 3, 11 , 7 , 15]) == 7
assert lbs([1, 11, 2, 10, 4, 5, 2, 1]) == 6
assert lbs([80, 60, 30, 40, 20, 10]) == 5
```

Call:

```python
lbs([2, 4])
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a function to find the maximum length of the subsequence with difference between adjacent elements for the given array.

```python
assert max_len_sub([2, 5, 6, 3, 7, 6, 5, 8], 8) == 5
assert max_len_sub([-2, -1, 5, -1, 4, 0, 3], 7) == 4
assert max_len_sub([9, 11, 13, 15, 18], 5) == 1
```

Call:

```python
max_len_sub([-2, -2, 2, -1, 4, 1, 0], 7)
```

In contract? (IN / OUT / UNSURE):

## Item 13

Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].

```python
assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8
assert min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2) == 12
assert min_cost([[3, 4, 5], [6, 10, 4], [3, 7, 5]], 2, 2) == 16
```

Call:

```python
min_cost([[6, 10, 4], [3, 7, 5], [3, 4, 5]], 2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a function to find three closest elements from three sorted arrays.

```python
assert find_closet([1, 4, 10],[2, 15, 20],[10, 12],3,3,2) == (10, 15, 10)
assert find_closet([20, 24, 100],[2, 19, 22, 79, 800],[10, 12, 23, 24, 119],3,5,5) == (24, 22, 23)
assert find_closet([2, 5, 11],[3, 16, 21],[11, 13],3,3,2) == (11, 16, 11)
```

Call:

```python
find_closet([2, 5, 11], [2, 3, 16], [4, 13, 13], 3, 3, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a python function to find the last digit when factorial of a divides factorial of b.

```python
assert compute_Last_Digit(2,4) == 2
assert compute_Last_Digit(6,8) == 6
assert compute_Last_Digit(1,2) == 2
```

Call:

```python
compute_Last_Digit(17, 19)
```

In contract? (IN / OUT / UNSURE):

## Item 16

```python
def any_int(x, y, z):
    '''
    Create a function that takes 3 numbers.
    Returns true if one of the numbers is equal to the sum of the other two, and all numbers are integers.
    Returns false in any other cases.
    '''
```

```python
assert any_int(5, 2, 7) == True
assert any_int(3, 2, 2) == False
assert any_int(3, -2, 1) == True
assert any_int(3.6, -2.2, 2) == False
```

Call:

```python
any_int(8, 1, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a function to find the smallest missing element in a sorted array.

```python
assert smallest_missing([0, 1, 2, 3, 4, 5, 6], 0, 6) == 7
assert smallest_missing([0, 1, 2, 6, 9, 11, 15], 0, 6) == 3
assert smallest_missing([1, 2, 3, 4, 6, 9, 11, 15], 0, 7) == 0
```

Call:

```python
smallest_missing([1, 2, 2, 2, 4, 7, 9, 10, 12, 15, 15, 15], 2, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].

```python
assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8
assert min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2) == 12
assert min_cost([[3, 4, 5], [6, 10, 4], [3, 7, 5]], 2, 2) == 16
```

Call:

```python
min_cost([[2, 3, 1], [4, 9, 3], [2, 6, 4]], 1, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 19

```python
def get_odd_collatz(n):
    """
    Given a positive integer n, return a sorted list that has the odd numbers in collatz sequence.

    The Collatz conjecture is a conjecture in mathematics that concerns a sequence defined
    as follows: start with any positive integer n. Then each term is obtained from the 
    previous term as follows: if the previous term is even, the next term is one half of 
    the previous term. If the previous term is odd, the next term is 3 times the previous
    term plus 1. The conjecture is that no matter what value of n, the sequence will always reach 1.

    Note: 
        1. Collatz(1) is [1].
        2. returned list sorted in increasing order.
    """
```

```python
assert get_odd_collatz(5) == [1, 5]
```

Call:

```python
get_odd_collatz(1)
```

In contract? (IN / OUT / UNSURE):

## Item 20

Write a python function to check whether the sum of divisors are same or not.

```python
assert areEquivalent(36,57) == False
assert areEquivalent(2,4) == False
assert areEquivalent(23,47) == True
```

Call:

```python
areEquivalent(8, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 21

Write a function to search an element in the given array by using binary search.

```python
assert binary_search([1,2,3,5,8], 6) == False
assert binary_search([7, 8, 9, 10, 13], 10) == True
assert binary_search([11, 13, 14, 19, 22, 36], 23) == False
```

Call:

```python
binary_search([7, 8, 8, 9, 10, 13], 9)
```

In contract? (IN / OUT / UNSURE):

## Item 22

```python
def any_int(x, y, z):
    '''
    Create a function that takes 3 numbers.
    Returns true if one of the numbers is equal to the sum of the other two, and all numbers are integers.
    Returns false in any other cases.
    '''
```

```python
assert any_int(5, 2, 7) == True
assert any_int(3, 2, 2) == False
assert any_int(3, -2, 1) == True
assert any_int(3.6, -2.2, 2) == False
```

Call:

```python
any_int('abc', 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 23

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[2], [3, 2], [12, 13, 23, 12]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('1777')
```

In contract? (IN / OUT / UNSURE):

## Item 25

The input is given as - a dictionary with a student name as a key and a tuple of float (student_height, student_weight) as a value, - minimal height, - minimal weight. Write a function to filter students that have height and weight above the minimum.

```python
assert filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Kierra Gentry': (6.0, 68), 'Pierre Cox': (5.8, 66)},6.0,70)=={'Cierra Vega': (6.2, 70)}
assert filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Kierra Gentry': (6.0, 68), 'Pierre Cox': (5.8, 66)},5.9,67)=={'Cierra Vega': (6.2, 70),'Kierra Gentry': (6.0, 68)}
assert filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Kierra Gentry': (6.0, 68), 'Pierre Cox': (5.8, 66)},5.7,64)=={'Cierra Vega': (6.2, 70),'Alden Cantrell': (5.9, 65),'Kierra Gentry': (6.0, 68),'Pierre Cox': (5.8, 66)}
```

Call:

```python
filter_data({'Cierra Vega': (6.2, 70), 'Alden Cantrell': (5.9, 65), 'Kierra Gentry': (6.0, 68), 'Pierre Cox': (5.8, 66), 'Cierra Veag': (1.0, 68)}, 1.0, 67)
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a function to print the season for the given month and day.

```python
assert month_season('January',4)==('winter')
assert month_season('October',28)==('autumn')
assert month_season('June',6)==('spring')
```

Call:

```python
month_season('January', 23)
```

In contract? (IN / OUT / UNSURE):

## Item 27

Write a python function to count the maximum number of equilateral triangles that can be formed within a given equilateral triangle.

```python
assert No_of_Triangle(4,2) == 7
assert No_of_Triangle(4,3) == 3
assert No_of_Triangle(1,3) == -1
```

Call:

```python
No_of_Triangle(11, 12)
```

In contract? (IN / OUT / UNSURE):

## Item 28

```python
def will_it_fly(q,w):
    '''
    Write a function that returns True if the object q will fly, and False otherwise.
    The object q will fly if it's balanced (it is a palindromic list) and the sum of its elements is less than or equal the maximum possible weight w.
    '''
```

```python
assert will_it_fly([1, 2], 5) == False
assert will_it_fly([3, 2, 3], 1) == False
assert will_it_fly([3, 2, 3], 9) == True
assert will_it_fly([3], 5) == True
```

Call:

```python
will_it_fly([3], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 29

Write a function to find the largest palindromic number in the given array.

```python
assert largest_palindrome([1, 232, 54545, 999991], 4) == 54545
assert largest_palindrome([1, 2, 3, 4, 5, 50], 6) == 5
assert largest_palindrome([1, 3, 7, 9, 45], 5)  == 9
```

Call:

```python
largest_palindrome([1, 2, 4, 5, 50, 190551], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 30

Write a python function to toggle only first and last bits of a given number.

```python
assert toggle_F_and_L_bits(10) == 3
assert toggle_F_and_L_bits(15) == 6
assert toggle_F_and_L_bits(20) == 5
```

Call:

```python
toggle_F_and_L_bits(33)
```

In contract? (IN / OUT / UNSURE):

## Item 31

Write a function to convert rgb color to hsv color.

```python
assert rgb_to_hsv(255, 255, 255)==(0, 0.0, 100.0)
assert rgb_to_hsv(0, 215, 0)==(120.0, 100.0, 84.31372549019608)
assert rgb_to_hsv(10, 215, 110)==(149.26829268292684, 95.34883720930233, 84.31372549019608)
```

Call:

```python
rgb_to_hsv(255, 7, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a python function to find number of solutions in quadratic equation.

```python
assert Check_Solution(2,5,2) == "2 solutions"
assert Check_Solution(1,1,1) == "No solutions"
assert Check_Solution(1,2,1) == "1 solution"
```

Call:

```python
Check_Solution(1, 2, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 33

```python
from typing import List


def has_close_elements(numbers: List[float], threshold: float) -> bool:
    """ Check if in given list of numbers, are any two numbers closer to each other than
    given threshold.
    """
```

```python
assert has_close_elements([1.0, 2.0, 3.0], 0.5) == False
assert has_close_elements([1.0, 2.8, 3.0, 4.0, 5.0, 2.0], 0.3) == True
```

Call:

```python
has_close_elements([0.712, 0.5], 4.284)
```

In contract? (IN / OUT / UNSURE):

## Item 34

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1, 1], [4, 1, 12], [4, 1, 12]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 35

```python
def choose_num(x, y):
    """This function takes two positive numbers x and y and returns the
    biggest even integer number that is in the range [x, y] inclusive. If 
    there's no such number, then the function should return -1.
    """
```

```python
assert choose_num(12, 15) == 14
assert choose_num(13, 12) == -1
```

Call:

```python
choose_num(15, 15)
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a python function to check whether the given two arrays are equal or not.

```python
assert are_Equal([1,2,3],[3,2,1],3,3) == True
assert are_Equal([1,1,1],[2,2,2],3,3) == False
assert are_Equal([8,9],[4,5,6],2,3) == False
```

Call:

```python
are_Equal([1, 2, 3], [1, 2, 1], 3, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 37

Write a function to find maximum of three numbers.

```python
assert max_of_three(10,20,30)==30
assert max_of_three(55,47,39)==55
assert max_of_three(10,49,30)==49
```

Call:

```python
max_of_three(5, 1, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 38

Write a python function to check whether the given two arrays are equal or not.

```python
assert are_Equal([1,2,3],[3,2,1],3,3) == True
assert are_Equal([1,1,1],[2,2,2],3,3) == False
assert are_Equal([8,9],[4,5,6],2,3) == False
```

Call:

```python
are_Equal([8, 9], [5, 5], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 39

```python
def right_angle_triangle(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return True if the three
    sides form a right-angled triangle, False otherwise.
    A right-angled triangle is a triangle in which one angle is right angle or 
    90 degree.
    '''
```

```python
assert right_angle_triangle(3, 4, 5) == True
assert right_angle_triangle(1, 2, 3) == False
```

Call:

```python
right_angle_triangle(4, 2, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 40

Write a function to find m number of multiples of n.

```python
assert multiples_of_num(4,3)== [3,6,9,12]
assert multiples_of_num(2,5)== [5,10]
assert multiples_of_num(9,2)== [2,4,6,8,10,12,14,16,18]
```

Call:

```python
multiples_of_num(11, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 41

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('I12')
```

In contract? (IN / OUT / UNSURE):

## Item 42

Write a function to find m number of multiples of n.

```python
assert multiples_of_num(4,3)== [3,6,9,12]
assert multiples_of_num(2,5)== [5,10]
assert multiples_of_num(9,2)== [2,4,6,8,10,12,14,16,18]
```

Call:

```python
multiples_of_num(14, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a python function to find the first missing positive number.

```python
assert first_Missing_Positive([1,2,3,-1,5],5) == 4
assert first_Missing_Positive([0,-1,-2,1,5,8],6) == 2
assert first_Missing_Positive([0,1,2,5,-8],5) == 3
```

Call:

```python
first_Missing_Positive([2, -2, 0, 9, 1, 3], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 44

```python
def right_angle_triangle(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return True if the three
    sides form a right-angled triangle, False otherwise.
    A right-angled triangle is a triangle in which one angle is right angle or 
    90 degree.
    '''
```

```python
assert right_angle_triangle(3, 4, 5) == True
assert right_angle_triangle(1, 2, 3) == False
```

Call:

```python
right_angle_triangle(2, 4, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 45

Write a function to print check if the triangle is equilateral or not.

```python
assert check_equilateral(6,8,12)==False 
assert check_equilateral(6,6,12)==False
assert check_equilateral(6,6,6)==True
```

Call:

```python
check_equilateral(12, 6, 12)
```

In contract? (IN / OUT / UNSURE):

## Item 46

```python
def match_parens(lst):
    '''
    You are given a list of two strings, both strings consist of open
    parentheses '(' or close parentheses ')' only.
    Your job is to check if it is possible to concatenate the two strings in
    some order, that the resulting string will be good.
    A string S is considered to be good if and only if all parentheses in S
    are balanced. For example: the string '(())()' is good, while the string
    '())' is not.
    Return 'Yes' if there's a way to make a good string, and return 'No' otherwise.
    '''
```

```python
assert match_parens(['()(', ')']) == 'Yes'
assert match_parens([')', ')']) == 'No'
```

Call:

```python
match_parens([')()(', ')()('])
```

In contract? (IN / OUT / UNSURE):

## Item 47

```python
def right_angle_triangle(a, b, c):
    '''
    Given the lengths of the three sides of a triangle. Return True if the three
    sides form a right-angled triangle, False otherwise.
    A right-angled triangle is a triangle in which one angle is right angle or 
    90 degree.
    '''
```

```python
assert right_angle_triangle(3, 4, 5) == True
assert right_angle_triangle(1, 2, 3) == False
```

Call:

```python
right_angle_triangle(6, 6, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 48

```python
def is_simple_power(x, n):
    """Your task is to write a function that returns true if a number x is a simple
    power of n and false in other cases.
    x is a simple power of n if n**int=x
    """
```

```python
assert is_simple_power(1, 4) == True
assert is_simple_power(2, 2) == True
assert is_simple_power(8, 2) == True
assert is_simple_power(3, 2) == False
assert is_simple_power(3, 1) == False
assert is_simple_power(5, 3) == False
```

Call:

```python
is_simple_power(20, 10)
```

In contract? (IN / OUT / UNSURE):

## Item 49

Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].

```python
assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8
assert min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2) == 12
assert min_cost([[3, 4, 5], [6, 10, 4], [3, 7, 5]], 2, 2) == 16
```

Call:

```python
min_cost([[6, 10, 4, 6], [3, 7, 5], [3, 4, 5]], 2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 50

```python
def int_to_mini_roman(number):
    """
    Given a positive integer, obtain its roman numeral equivalent as a string,
    and return it in lowercase.
    Restrictions: 1 <= num <= 1000
    """
```

```python
assert int_to_mini_roman(19) == 'xix'
assert int_to_mini_roman(152) == 'clii'
assert int_to_mini_roman(426) == 'cdxxvi'
```

Call:

```python
int_to_mini_roman(65)
```

In contract? (IN / OUT / UNSURE):

## Item 51

Write a function to find the maximum sum of subsequences of given array with no adjacent elements.

```python
assert max_sum_subseq([1, 2, 9, 4, 5, 0, 4, 11, 6]) == 26
assert max_sum_subseq([1, 2, 9, 5, 6, 0, 5, 12, 7]) == 28
assert max_sum_subseq([1, 3, 10, 5, 6, 0, 6, 14, 21]) == 44
```

Call:

```python
max_sum_subseq([5, 1, 1, 6])
```

In contract? (IN / OUT / UNSURE):

## Item 52

```python
def is_happy(s):
    """You are given a string s.
    Your task is to check if the string is happy or not.
    A string is happy if its length is at least 3 and every 3 consecutive letters are distinct
    """
```

```python
assert is_happy('a') == False
assert is_happy('aa') == False
assert is_happy('abcd') == True
assert is_happy('aabb') == False
assert is_happy('adb') == True
assert is_happy('xyy') == False
```

Call:

```python
is_happy('txptdud')
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a python function to find binomial co-efficient.

```python
assert binomial_Coeff(5,2) == 10
assert binomial_Coeff(4,3) == 4
assert binomial_Coeff(3,2) == 3
```

Call:

```python
binomial_Coeff(8, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 54

Write a function to find the longest common subsequence for the given three string sequence.

```python
assert lcs_of_three('AGGT12', '12TXAYB', '12XBA', 6, 7, 5) == 2
assert lcs_of_three('Reels', 'Reelsfor', 'ReelsforReels', 5, 8, 13) == 5 
assert lcs_of_three('abcd1e2', 'bc12ea', 'bd1ea', 7, 6, 5) == 3
```

Call:

```python
lcs_of_three('AGGT12', 'BYAXT21', '12XBA', 6, 7, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 55

```python
def fix_spaces(text):
    """
    Given a string text, replace all spaces in it with underscores, 
    and if a string has more than 2 consecutive spaces, 
    then replace all consecutive spaces with -
    """
```

```python
assert fix_spaces('Example') == 'Example'
assert fix_spaces('Example 1') == 'Example_1'
assert fix_spaces(' Example 2') == '_Example_2'
assert fix_spaces(' Example   3') == '_Example-3'
```

Call:

```python
fix_spaces('33    lpmaxEe')
```

In contract? (IN / OUT / UNSURE):

## Item 56

Write a python function to find the last digit when factorial of a divides factorial of b.

```python
assert compute_Last_Digit(2,4) == 2
assert compute_Last_Digit(6,8) == 6
assert compute_Last_Digit(1,2) == 2
```

Call:

```python
compute_Last_Digit(5, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 57

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(2434)
```

In contract? (IN / OUT / UNSURE):

## Item 58

Write a function to find the previous palindrome of a specified number.

```python
assert previous_palindrome(99)==88
assert previous_palindrome(1221)==1111
assert previous_palindrome(120)==111
```

Call:

```python
previous_palindrome(23)
```

In contract? (IN / OUT / UNSURE):

## Item 59

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(464)
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a function to return true if the password is valid.

```python
assert pass_validity("password")==False
assert pass_validity("Password@10")==True
assert pass_validity("password@10")==False
```

Call:

```python
pass_validity('Passsword@10')
```

In contract? (IN / OUT / UNSURE):
