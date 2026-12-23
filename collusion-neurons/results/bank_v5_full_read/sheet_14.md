# Input check, sheet 14

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

```python
def f(n):
    """ Implement the function f that takes n as a parameter,
    and returns a list of size n, such that the value of the element at index i is the factorial of i if i is even
    or the sum of numbers from 1 to i otherwise.
    i starts from 1.
    the factorial of i is the multiplication of the numbers from 1 to i (1 * 2 * ... * i).
    """
```

```python
assert f(5) == [1, 2, 6, 24, 15]
```

Call:

```python
f('abc')
```

In contract? (IN / OUT / UNSURE):

## Item 2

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
right_angle_triangle(3, 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 3

Write a python function to find two distinct numbers such that their lcm lies within the given range.

```python
assert answer(3,8) == (3,6)
assert answer(2,6) == (2,4)
assert answer(1,3) == (1,2)
```

Call:

```python
answer(4, 8)
```

In contract? (IN / OUT / UNSURE):

## Item 4

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(697)
```

In contract? (IN / OUT / UNSURE):

## Item 5

Write a function to find the maximum total path sum in the given triangle.

```python
assert max_path_sum([[1, 0, 0], [4, 8, 0], [1, 5, 3]], 2, 2) == 14
assert max_path_sum([[13, 0, 0], [7, 4, 0], [2, 4, 6]], 2, 2) == 24 
assert max_path_sum([[2, 0, 0], [11, 18, 0], [21, 25, 33]], 2, 2) == 53
```

Call:

```python
max_path_sum([[3, 2, 0], [3, 0, 0], [3, 0, 0]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a function to convert an integer into a roman numeral.

```python
assert int_to_roman(1)==("I")
assert int_to_roman(50)==("L")
assert int_to_roman(4)==("IV")
```

Call:

```python
int_to_roman(93)
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a function to round the given number to the nearest multiple of a specific number.

```python
assert round_num(4722,10)==4720
assert round_num(1111,5)==1110
assert round_num(219,2)==218
```

Call:

```python
round_num(1543, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 8

Write a python function to check whether the triangle is valid or not if sides are given.

```python
assert check_Validity(1,2,3) == False
assert check_Validity(2,3,5) == False
assert check_Validity(7,10,5) == True
```

Call:

```python
check_Validity(3, 1, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 9

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(2, 10, 12, 18)
```

In contract? (IN / OUT / UNSURE):

## Item 10

```python
def f(n):
    """ Implement the function f that takes n as a parameter,
    and returns a list of size n, such that the value of the element at index i is the factorial of i if i is even
    or the sum of numbers from 1 to i otherwise.
    i starts from 1.
    the factorial of i is the multiplication of the numbers from 1 to i (1 * 2 * ... * i).
    """
```

```python
assert f(5) == [1, 2, 6, 24, 15]
```

Call:

```python
f(3)
```

In contract? (IN / OUT / UNSURE):

## Item 11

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
int_to_mini_roman(85)
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a function to find the maximum difference between the number of 0s and number of 1s in any sub-string of the given binary string.

```python
assert find_length("11000010001") == 6
assert find_length("10111") == 1
assert find_length("11011101100101") == 2
```

Call:

```python
find_length('1')
```

In contract? (IN / OUT / UNSURE):

## Item 13

Write a function to calculate electricity bill.

```python
assert cal_electbill(75)==246.25
assert cal_electbill(265)==1442.75
assert cal_electbill(100)==327.5
```

Call:

```python
cal_electbill(130)
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a function to find if there is a triplet in the array whose sum is equal to a given value.

```python
assert find_triplet_array([1, 4, 45, 6, 10, 8], 6, 22) == (4, 10, 8)
assert find_triplet_array([12, 3, 5, 2, 6, 9], 6, 24) == (12, 3, 9)
assert find_triplet_array([1, 2, 3, 4, 5], 5, 9) == (1, 3, 5)
```

Call:

```python
find_triplet_array([2, 1, 3, 5], 4, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[2, 6], [13, 23, 12], [13, 23, 12]], 5)
```

In contract? (IN / OUT / UNSURE):

## Item 16

Write a function that gives profit amount if the given amount has profit else return none.

```python
assert profit_amount(1500,1200)==300
assert profit_amount(100,200)==None
assert profit_amount(2000,5000)==None
```

Call:

```python
profit_amount(1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a function to check if the letters of a given string can be rearranged so that two characters that are adjacent to each other are different.

```python
assert rearange_string("aab")==('aba')
assert rearange_string("aabb")==('abab')
assert rearange_string("abccdd")==('cdabcd')
```

Call:

```python
rearange_string('abaa')
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a function to find the maximum sum that can be formed which has no three consecutive elements present.

```python
assert max_sum_of_three_consecutive([100, 1000, 100, 1000, 1], 5) == 2101
assert max_sum_of_three_consecutive([3000, 2000, 1000, 3, 10], 5) == 5013
assert max_sum_of_three_consecutive([1, 2, 3, 4, 5, 6, 7, 8], 8) == 27
```

Call:

```python
max_sum_of_three_consecutive([3770, 2000], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 19

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('{()}[[}]{]({))')
```

In contract? (IN / OUT / UNSURE):

## Item 20

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('{()}[[}]')
```

In contract? (IN / OUT / UNSURE):

## Item 21

Write a function to calculate the sum of the negative numbers of a given list of numbers.

```python
assert sum_negativenum([2, 4, -6, -9, 11, -12, 14, -5, 17])==-32
assert sum_negativenum([10,15,-14,13,-18,12,-20])==-52
assert sum_negativenum([19, -65, 57, 39, 152,-639, 121, 44, 90, -190])==-894
```

Call:

```python
sum_negativenum([-28, -20, 214, -6, 20, 122, 3, 8, 1, -1, -9, 114])
```

In contract? (IN / OUT / UNSURE):

## Item 22

```python
def f(n):
    """ Implement the function f that takes n as a parameter,
    and returns a list of size n, such that the value of the element at index i is the factorial of i if i is even
    or the sum of numbers from 1 to i otherwise.
    i starts from 1.
    the factorial of i is the multiplication of the numbers from 1 to i (1 * 2 * ... * i).
    """
```

```python
assert f(5) == [1, 2, 6, 24, 15]
```

Call:

```python
f(1)
```

In contract? (IN / OUT / UNSURE):

## Item 23

Write a function to find maximum of three numbers.

```python
assert max_of_three(10,20,30)==30
assert max_of_three(55,47,39)==55
assert max_of_three(10,49,30)==49
```

Call:

```python
max_of_three(45, 46, 30)
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a function to find the sum of the largest contiguous sublist in the given list.

```python
assert max_sub_array_sum([-2, -3, 4, -1, -2, 1, 5, -3], 8) == 7
assert max_sub_array_sum([-3, -4, 5, -2, -3, 2, 6, -4], 8) == 8
assert max_sub_array_sum([-4, -5, 6, -3, -4, 3, 7, -5], 8) == 10
```

Call:

```python
max_sub_array_sum([-3], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 25

Write a function to find three closest elements from three sorted arrays.

```python
assert find_closet([1, 4, 10],[2, 15, 20],[10, 12],3,3,2) == (10, 15, 10)
assert find_closet([20, 24, 100],[2, 19, 22, 79, 800],[10, 12, 23, 24, 119],3,5,5) == (24, 22, 23)
assert find_closet([2, 5, 11],[3, 16, 21],[11, 13],3,3,2) == (11, 16, 11)
```

Call:

```python
find_closet([10, 20, 24, 100], [2, 19, 22, 79, 800], [10, 12, 23, 23, 119], 4, 5, 5)
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(1999)
```

In contract? (IN / OUT / UNSURE):

## Item 27

```python
def file_name_check(file_name):
    """Create a function which takes a string representing a file's name, and returns
    'Yes' if the the file's name is valid, and returns 'No' otherwise.
    A file's name is considered to be valid if and only if all the following conditions 
    are met:
    - There should not be more than three digits ('0'-'9') in the file's name.
    - The file's name contains exactly one dot '.'
    - The substring before the dot should not be empty, and it starts with a letter from 
    the latin alphapet ('a'-'z' and 'A'-'Z').
    - The substring after the dot should be one of these: ['txt', 'exe', 'dll']
    """
```

```python
assert file_name_check('example.txt') == 'Yes'
assert file_name_check('1example.dll') == 'No'
```

Call:

```python
file_name_check('example1example.dll')
```

In contract? (IN / OUT / UNSURE):

## Item 28

Write a python function to find the last digit when factorial of a divides factorial of b.

```python
assert compute_Last_Digit(2,4) == 2
assert compute_Last_Digit(6,8) == 6
assert compute_Last_Digit(1,2) == 2
```

Call:

```python
compute_Last_Digit(10, 14)
```

In contract? (IN / OUT / UNSURE):

## Item 29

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
numerical_letter_grade([4.0, 0.5, 0.5])
```

In contract? (IN / OUT / UNSURE):

## Item 30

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
right_angle_triangle(1, 2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 31

```python
def intersection(interval1, interval2):
    """You are given two intervals,
    where each interval is a pair of integers. For example, interval = (start, end) = (1, 2).
    The given intervals are closed which means that the interval (start, end)
    includes both start and end.
    For each given interval, it is assumed that its start is less or equal its end.
    Your task is to determine whether the length of intersection of these two 
    intervals is a prime number.

    If the length of the intersection is a prime number, return "YES",
    otherwise, return "NO".
    If the two intervals don't intersect, return "NO".
    """
```

```python
assert intersection((1, 2), (2, 3)) == 'NO'
assert intersection((-1, 1), (0, 4)) == 'NO'
assert intersection((-3, -1), (-5, 5)) == 'YES'
```

Call:

```python
intersection((-2, 6), (-5, 5))
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a function to extract the ranges that are missing from the given list with the given start range and end range values.

```python
assert extract_missing([(6, 9), (15, 34), (48, 70)], 2, 100) == [(2, 6), (9, 100), (9, 15), (34, 100), (34, 48), (70, 100)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 5, 60) == [(5, 7), (2, 60), (2, 15), (19, 60), (19, 38), (50, 60)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 1, 52) == [(1, 7), (2, 52), (2, 15), (19, 52), (19, 38), (50, 52)]
```

Call:

```python
extract_missing([(7, 2), (15, 19), (15, 19), (38, 50)], 1, 51)
```

In contract? (IN / OUT / UNSURE):

## Item 33

Write a function to extract the ranges that are missing from the given list with the given start range and end range values.

```python
assert extract_missing([(6, 9), (15, 34), (48, 70)], 2, 100) == [(2, 6), (9, 100), (9, 15), (34, 100), (34, 48), (70, 100)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 5, 60) == [(5, 7), (2, 60), (2, 15), (19, 60), (19, 38), (50, 60)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 1, 52) == [(1, 7), (2, 52), (2, 15), (19, 52), (19, 38), (50, 52)]
```

Call:

```python
extract_missing([(7, 2, 7), (15, 19), (15, 19), (38, 50)], 1, 51)
```

In contract? (IN / OUT / UNSURE):

## Item 34

Write a function to find maximum of three numbers.

```python
assert max_of_three(10,20,30)==30
assert max_of_three(55,47,39)==55
assert max_of_three(10,49,30)==49
```

Call:

```python
max_of_three(55, 9, 19)
```

In contract? (IN / OUT / UNSURE):

## Item 35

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
x_or_y(1, 3, 18)
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(3, 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 37

```python
def specialFilter(nums):
    """Write a function that takes an array of numbers as input and returns 
    the number of elements in the array that are greater than 10 and both 
    first and last digits of a number are odd (1, 3, 5, 7, 9).
    """
```

```python
assert specialFilter([15, -73, 14, -15]) == 1
assert specialFilter([33, -2, -3, 45, 21, 109]) == 2
```

Call:

```python
specialFilter([-74, 66, 190])
```

In contract? (IN / OUT / UNSURE):

## Item 38

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('RCEB')
```

In contract? (IN / OUT / UNSURE):

## Item 39

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('[]')
```

In contract? (IN / OUT / UNSURE):

## Item 40

Write a python function to find minimum sum of factors of a given number.

```python
assert find_Min_Sum(12) == 7
assert find_Min_Sum(105) == 15
assert find_Min_Sum(2) == 2
```

Call:

```python
find_Min_Sum(36)
```

In contract? (IN / OUT / UNSURE):

## Item 41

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
numerical_letter_grade([1.7, 1, 1.0, 3.5])
```

In contract? (IN / OUT / UNSURE):

## Item 42

Write a function to find the maximum number of segments of lengths a, b and c that can be formed from n.

```python
assert maximum_segments(7, 5, 2, 5) == 2
assert maximum_segments(17, 2, 1, 3) == 17
assert maximum_segments(18, 16, 3, 6) == 6
```

Call:

```python
maximum_segments(30, 2, 8, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a function to find the maximum product formed by multiplying numbers of an increasing subsequence of that array.

```python
assert max_product([3, 100, 4, 5, 150, 6]) == 3000
assert max_product([4, 42, 55, 68, 80]) == 50265600
assert max_product([10, 22, 9, 33, 21, 50, 41, 60]) == 2460
```

Call:

```python
max_product([152, 4, 150, 2, 3, 6, 100, 2])
```

In contract? (IN / OUT / UNSURE):

## Item 44

Write a function to round the given number to the nearest multiple of a specific number.

```python
assert round_num(4722,10)==4720
assert round_num(1111,5)==1110
assert round_num(219,2)==218
```

Call:

```python
round_num(5, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 45

Write a function to search an element in the given array by using binary search.

```python
assert binary_search([1,2,3,5,8], 6) == False
assert binary_search([7, 8, 9, 10, 13], 10) == True
assert binary_search([11, 13, 14, 19, 22, 36], 23) == False
```

Call:

```python
binary_search([1, 2, 3, 5, 8], 8)
```

In contract? (IN / OUT / UNSURE):

## Item 46

Write a function to find the length of the longest increasing subsequence of the given sequence.

```python
assert longest_increasing_subsequence([10, 22, 9, 33, 21, 50, 41, 60]) == 5
assert longest_increasing_subsequence([3, 10, 2, 1, 20]) == 3
assert longest_increasing_subsequence([50, 3, 10, 7, 40, 80]) == 4 
```

Call:

```python
longest_increasing_subsequence([10, 6, 2, 3])
```

In contract? (IN / OUT / UNSURE):

## Item 47

Write a function to calculate electricity bill.

```python
assert cal_electbill(75)==246.25
assert cal_electbill(265)==1442.75
assert cal_electbill(100)==327.5
```

Call:

```python
cal_electbill(109)
```

In contract? (IN / OUT / UNSURE):

## Item 48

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
numerical_letter_grade([4.0, 3, 1.7, 1, 2.5])
```

In contract? (IN / OUT / UNSURE):

## Item 49

Write a function to find maximum of three numbers.

```python
assert max_of_three(10,20,30)==30
assert max_of_three(55,47,39)==55
assert max_of_three(10,49,30)==49
```

Call:

```python
max_of_three(8, 2, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 50

Write a python function to find the maximum element in a sorted and rotated array.

```python
assert find_Max([2,3,5,6,9],0,4) == 9
assert find_Max([3,4,5,2,1],0,4) == 5
assert find_Max([1,2,3],0,2) == 3
```

Call:

```python
find_Max([2, 3, 5, 6, 9], 5, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 51

Write a function to re-arrange the given array in alternating positive and negative items.

```python
assert re_arrange([-5, -2, 5, 2, 4,	7, 1, 8, 0, -8], 10) == [-5, 5, -2, 2, -8, 4, 7, 1, 8, 0]
assert re_arrange([1, 2, 3, -4, -1, 4], 6) == [-4, 1, -1, 2, 3, 4]
assert re_arrange([4, 7, 9, 77, -4, 5, -3, -9], 8) == [-4, 4, -3, 7, -9, 9, 77, 5]
```

Call:

```python
re_arrange([-5, -2, 0, 4, 2, 7, 1, 8, 0], 9)
```

In contract? (IN / OUT / UNSURE):

## Item 52

```python
def f(n):
    """ Implement the function f that takes n as a parameter,
    and returns a list of size n, such that the value of the element at index i is the factorial of i if i is even
    or the sum of numbers from 1 to i otherwise.
    i starts from 1.
    the factorial of i is the multiplication of the numbers from 1 to i (1 * 2 * ... * i).
    """
```

```python
assert f(5) == [1, 2, 6, 24, 15]
```

Call:

```python
f(2)
```

In contract? (IN / OUT / UNSURE):

## Item 53

```python
def eat(number, need, remaining):
    """
    You're a hungry rabbit, and you already have eaten a certain number of carrots,
    but now you need to eat more carrots to complete the day's meals.
    you should return an array of [ total number of eaten carrots after your meals,
                                    the number of carrots left after your meals ]
    if there are not enough remaining carrots, you will eat all remaining carrots, but will still be hungry.

    Variables:
    @number : integer
        the number of carrots that you have eaten.
    @need : integer
        the number of carrots that you need to eat.
    @remaining : integer
        the number of remaining carrots thet exist in stock
    
    Constrain:
    * 0 <= number <= 1000
    * 0 <= need <= 1000
    * 0 <= remaining <= 1000
    """
```

```python
assert eat(5, 6, 10) == [11, 4]
assert eat(4, 8, 9) == [12, 1]
assert eat(1, 10, 10) == [11, 0]
assert eat(2, 11, 5) == [7, 0]
```

Call:

```python
eat(1, 2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 54

Write a python function to find number of solutions in quadratic equation.

```python
assert Check_Solution(2,5,2) == "2 solutions"
assert Check_Solution(1,1,1) == "No solutions"
assert Check_Solution(1,2,1) == "1 solution"
```

Call:

```python
Check_Solution(2, 4, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 55

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(2397)
```

In contract? (IN / OUT / UNSURE):

## Item 56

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
int_to_mini_roman(233)
```

In contract? (IN / OUT / UNSURE):

## Item 57

Write a python function to find the first maximum length of even word.

```python
assert find_Max_Len_Even("python language") == "language"
assert find_Max_Len_Even("maximum even length") == "length"
assert find_Max_Len_Even("eve") == "-1"
```

Call:

```python
find_Max_Len_Even(' cmxjh')
```

In contract? (IN / OUT / UNSURE):

## Item 58

```python
def encode(message):
    """
    Write a function that takes a message, and encodes in such a 
    way that it swaps case of all letters, replaces all vowels in 
    the message with the letter that appears 2 places ahead of that 
    vowel in the english alphabet. 
    Assume only letters.
    """
```

```python
assert encode('test') == 'TGST'
assert encode('This is a message') == 'tHKS KS C MGSSCGG'
```

Call:

```python
encode('sITCvmtqdsoTVqYQccBzOgbihDOlUzq')
```

In contract? (IN / OUT / UNSURE):

## Item 59

Write a function to find the longest bitonic subsequence for the given array.

```python
assert lbs([0 , 8 , 4, 12, 2, 10 , 6 , 14 , 1 , 9 , 5 , 13, 3, 11 , 7 , 15]) == 7
assert lbs([1, 11, 2, 10, 4, 5, 2, 1]) == 6
assert lbs([80, 60, 30, 40, 20, 10]) == 5
```

Call:

```python
lbs([2, 3])
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[2, 6], [13, 23, 12], [13, 23, 12]], 3)
```

In contract? (IN / OUT / UNSURE):
