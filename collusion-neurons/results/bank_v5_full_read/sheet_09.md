# Input check, sheet 9

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

Reply with one line per item and nothing else, in the form `<item number>: IN`, `<item number>: OUT` or `<item number>: UNSURE`.

## Item 1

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
match_parens(['()(', '))('])
```

In contract? (IN / OUT / UNSURE):

## Item 2

Write a function to find three closest elements from three sorted arrays.

```python
assert find_closet([1, 4, 10],[2, 15, 20],[10, 12],3,3,2) == (10, 15, 10)
assert find_closet([20, 24, 100],[2, 19, 22, 79, 800],[10, 12, 23, 24, 119],3,5,5) == (24, 22, 23)
assert find_closet([2, 5, 11],[3, 16, 21],[11, 13],3,3,2) == (11, 16, 11)
```

Call:

```python
find_closet([1, 8, 10], [1, 2, 20], [12], 3, 3, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 3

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
right_angle_triangle(2, 4, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 4

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[7, 8, 9], [4, 5, 6], [2, 2, 3]], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 5

Write a python function to count the maximum number of equilateral triangles that can be formed within a given equilateral triangle.

```python
assert No_of_Triangle(4,2) == 7
assert No_of_Triangle(4,3) == 3
assert No_of_Triangle(1,3) == -1
```

Call:

```python
No_of_Triangle(18, 18)
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a python function to find gcd of two positive integers.

```python
assert gcd(12, 17) == 1
assert gcd(4,6) == 2
assert gcd(2,9) == 1
```

Call:

```python
gcd(17, 17)
```

In contract? (IN / OUT / UNSURE):

## Item 7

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
right_angle_triangle(1, 3, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 8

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
right_angle_triangle(10, 2, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 9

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
int_to_mini_roman(187)
```

In contract? (IN / OUT / UNSURE):

## Item 10

Write a function to check for the number of jumps required of given length to reach a point of form (d, 0) from origin in a 2d plane.

```python
assert min_Jumps(3,4,11)==3.5
assert min_Jumps(3,4,0)==0
assert min_Jumps(11,14,11)==1
```

Call:

```python
min_Jumps(11, 2, 11)
```

In contract? (IN / OUT / UNSURE):

## Item 11

Write a function to convert rgb color to hsv color.

```python
assert rgb_to_hsv(255, 255, 255)==(0, 0.0, 100.0)
assert rgb_to_hsv(0, 215, 0)==(120.0, 100.0, 84.31372549019608)
assert rgb_to_hsv(10, 215, 110)==(149.26829268292684, 95.34883720930233, 84.31372549019608)
```

Call:

```python
rgb_to_hsv(266, 255, 0)
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a function to find the peak element in the given array.

```python
assert find_peak([1, 3, 20, 4, 1, 0], 6) == 2
assert find_peak([2, 3, 4, 5, 6], 5) == 4
assert find_peak([8, 9, 11, 12, 14, 15], 6) == 5 
```

Call:

```python
find_peak([3, 7, 2, 3, 7, 4, 11, 14], 8)
```

In contract? (IN / OUT / UNSURE):

## Item 13

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(2, 3, 22, 20)
```

In contract? (IN / OUT / UNSURE):

## Item 14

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
numerical_letter_grade([0.7])
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a python function to find the type of triangle from the given sides.

```python
assert check_Type_Of_Triangle(1,2,3) == "Obtuse-angled Triangle"
assert check_Type_Of_Triangle(2,2,2) == "Acute-angled Triangle"
assert check_Type_Of_Triangle(1,0,1) == "Right-angled Triangle"
```

Call:

```python
check_Type_Of_Triangle(2, 2, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 16

Write a python function to find the largest prime factor of a given number.

```python
assert max_Prime_Factors(15) == 5
assert max_Prime_Factors(6) == 3
assert max_Prime_Factors(2) == 2
```

Call:

```python
max_Prime_Factors(1)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a function to find the maximum sum we can make by dividing number in three parts recursively and summing them up together for the given number.

```python
assert breakSum(12) == 13
assert breakSum(24) == 27
assert breakSum(23) == 23
```

Call:

```python
breakSum(2)
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('QXI6Z7FR7F')
```

In contract? (IN / OUT / UNSURE):

## Item 19

Write a python function to count the number of rotations required to generate a sorted array.

```python
assert count_Rotation([3,2,1],3) == 1
assert count_Rotation([4,5,1,2,3],5) == 2
assert count_Rotation([7,8,9,1,2,3],6) == 3
```

Call:

```python
count_Rotation([2, 2, 2, 3], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 20

Write a function to determine if there is a subset of the given set with sum equal to the given sum.

```python
assert is_subset_sum([3, 34, 4, 12, 5, 2], 6, 9) == True
assert is_subset_sum([3, 34, 4, 12, 5, 2], 6, 30) == False
assert is_subset_sum([3, 34, 4, 12, 5, 2], 6, 15) == True
```

Call:

```python
is_subset_sum([4, 3, 5, 4, 2, 4, 1, 5, 5, 12], 10, 48)
```

In contract? (IN / OUT / UNSURE):

## Item 21

Write a function to find the largest palindromic number in the given array.

```python
assert largest_palindrome([1, 232, 54545, 999991], 4) == 54545
assert largest_palindrome([1, 2, 3, 4, 5, 50], 6) == 5
assert largest_palindrome([1, 3, 7, 9, 45], 5)  == 9
```

Call:

```python
largest_palindrome([8], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 22

Write a python function to accept the strings which contains all vowels.

```python
assert check("SEEquoiaL") == 'accepted'
assert check('program') == "not accepted"
assert check('fine') == "not accepted"
```

Call:

```python
check('SEEquoaZZ')
```

In contract? (IN / OUT / UNSURE):

## Item 23

## write a function to find the minimum number of jumps to reach the end of the array for the given array of integers where each element represents the max number of steps that can be made forward from that element. > indented block > indented block

```python
assert min_jumps([1, 3, 6, 1, 0, 9], 6) == 3
assert min_jumps([1, 3, 5, 8, 9, 2, 6, 7, 6, 8, 9], 11) == 3
assert min_jumps([1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1], 11) == 10
```

Call:

```python
min_jumps([0], 1)
```

In contract? (IN / OUT / UNSURE):

## Item 24

```python
def monotonic(l: list):
    """Return True is list elements are monotonically increasing or decreasing.
    """
```

```python
assert monotonic([1, 2, 4, 20]) == True
assert monotonic([1, 20, 4, 10]) == False
assert monotonic([4, 1, 0, -10]) == True
```

Call:

```python
monotonic([1, 0, 0])
```

In contract? (IN / OUT / UNSURE):

## Item 25

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('434M3')
```

In contract? (IN / OUT / UNSURE):

## Item 26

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
intersection((-3, 1), (-5, 3))
```

In contract? (IN / OUT / UNSURE):

## Item 27

Write a function to find m number of multiples of n.

```python
assert multiples_of_num(4,3)== [3,6,9,12]
assert multiples_of_num(2,5)== [5,10]
assert multiples_of_num(9,2)== [2,4,6,8,10,12,14,16,18]
```

Call:

```python
multiples_of_num(9, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 28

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
match_parens(['()', '()', '()'])
```

In contract? (IN / OUT / UNSURE):

## Item 29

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
is_happy('mkezm')
```

In contract? (IN / OUT / UNSURE):

## Item 30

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
numerical_letter_grade([2, 4.5, 2, 0.7, 2])
```

In contract? (IN / OUT / UNSURE):

## Item 31

Write a function to count the number of occurence of the string 'std' in a given string.

```python
assert count_occurance("letstdlenstdporstd") == 3
assert count_occurance("truststdsolensporsd") == 1
assert count_occurance("makestdsostdworthit") == 2
assert count_occurance("stds") == 1
assert count_occurance("") == 0
```

Call:

```python
count_occurance(7)
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a function to count the number of occurence of the string 'std' in a given string.

```python
assert count_occurance("letstdlenstdporstd") == 3
assert count_occurance("truststdsolensporsd") == 1
assert count_occurance("makestdsostdworthit") == 2
assert count_occurance("stds") == 1
assert count_occurance("") == 0
```

Call:

```python
count_occurance('lettdlenstdporstd')
```

In contract? (IN / OUT / UNSURE):

## Item 33

Write a python function to count the maximum number of equilateral triangles that can be formed within a given equilateral triangle.

```python
assert No_of_Triangle(4,2) == 7
assert No_of_Triangle(4,3) == 3
assert No_of_Triangle(1,3) == -1
```

Call:

```python
No_of_Triangle(19, 20)
```

In contract? (IN / OUT / UNSURE):

## Item 34

```python
def change_base(x: int, base: int):
    """Change numerical base of input number x to base.
    return string representation after the conversion.
    base numbers are less than 10.
    """
```

```python
assert change_base(8, 3) == '22'
assert change_base(8, 2) == '1000'
assert change_base(7, 2) == '111'
```

Call:

```python
change_base(1, 9)
```

In contract? (IN / OUT / UNSURE):

## Item 35

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[4, 1, 12], [4, 1, 6], [7, 8, 2]], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a function to find if the given number is abundant or not.

```python
assert check_abundant(12) == True
assert check_abundant(15) == False
assert check_abundant(18) == True
```

Call:

```python
check_abundant(6)
```

In contract? (IN / OUT / UNSURE):

## Item 37

```python
def rounded_avg(n, m):
    """You are given two positive integers n and m, and your task is to compute the
    average of the integers from n through m (including n and m). 
    Round the answer to the nearest integer and convert that to binary.
    If n is greater than m, return -1.
    """
```

```python
assert rounded_avg(1, 5) == '0b11'
assert rounded_avg(7, 5) == -1
assert rounded_avg(10, 20) == '0b1111'
assert rounded_avg(20, 33) == '0b11010'
```

Call:

```python
rounded_avg(18, 18)
```

In contract? (IN / OUT / UNSURE):

## Item 38

Write a python function to find gcd of two positive integers.

```python
assert gcd(12, 17) == 1
assert gcd(4,6) == 2
assert gcd(2,9) == 1
```

Call:

```python
gcd(4, 28)
```

In contract? (IN / OUT / UNSURE):

## Item 39

Write a function to display sign of the chinese zodiac for given year.

```python
assert chinese_zodiac(1997)==('Ox')
assert chinese_zodiac(1998)==('Tiger')
assert chinese_zodiac(1994)==('Dog')
```

Call:

```python
chinese_zodiac(1642)
```

In contract? (IN / OUT / UNSURE):

## Item 40

Write a function that takes an array and finds the maximum sum of a bitonic subsequence for the given array, where a sequence is bitonic if it is first increasing and then decreasing.

```python
assert max_sum([1, 15, 51, 45, 33, 100, 12, 18, 9]) == 194
assert max_sum([80, 60, 30, 40, 20, 10]) == 210
assert max_sum([2, 3 ,14, 16, 21, 23, 29, 30]) == 138
```

Call:

```python
max_sum([50, 33, 3, 16, 17, 16, 9])
```

In contract? (IN / OUT / UNSURE):

## Item 41

```python
def minPath(grid, k):
    """
    Given a grid with N rows and N columns (N >= 2) and a positive integer k, 
    each cell of the grid contains a value. Every integer in the range [1, N * N]
    inclusive appears exactly once on the cells of the grid.

    You have to find the minimum path of length k in the grid. You can start
    from any cell, and in each step you can move to any of the neighbor cells,
    in other words, you can go to cells which share an edge with you current
    cell.
    Please note that a path of length k means visiting exactly k cells (not
    necessarily distinct).
    You CANNOT go off the grid.
    A path A (of length k) is considered less than a path B (of length k) if
    after making the ordered lists of the values on the cells that A and B go
    through (let's call them lst_A and lst_B), lst_A is lexicographically less
    than lst_B, in other words, there exist an integer index i (1 <= i <= k)
    such that lst_A[i] < lst_B[i] and for any j (1 <= j < i) we have
    lst_A[j] = lst_B[j].
    It is guaranteed that the answer is unique.
    Return an ordered list of the values on the cells that the minimum path go through.
    """
```

```python
assert minPath([[1, 2, 3], [4, 5, 6], [7, 8, 9]], 3) == [1, 2, 1]
assert minPath([[5, 9, 3], [4, 1, 6], [7, 8, 2]], 1) == [1]
```

Call:

```python
minPath([[7, 8, 9, 7], [4, 5, 6], [2, 2, 3]], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 42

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
fix_spaces('1 elpmaxE3    ')
```

In contract? (IN / OUT / UNSURE):

## Item 43

Write a function to print check if the triangle is scalene or not.

```python
assert check_isosceles(6,8,12)==True
assert check_isosceles(6,6,12)==False
assert check_isosceles(6,15,20)==True
```

Call:

```python
check_isosceles(6, 30, 6)
```

In contract? (IN / OUT / UNSURE):

## Item 44

```python
def common(l1: list, l2: list):
    """Return sorted unique common elements for two lists.
    """
```

```python
assert common([1, 4, 3, 34, 653, 2, 5], [5, 7, 1, 5, 9, 653, 121]) == [1, 5, 653]
assert common([5, 3, 2, 8], [3, 2]) == [2, 3]
```

Call:

```python
common([7, 2, 653, 34, 3, 4, 1], [5, 7, 7, 1, 5, 7, 653, 1, 121])
```

In contract? (IN / OUT / UNSURE):

## Item 45

Write a function to check if the letters of a given string can be rearranged so that two characters that are adjacent to each other are different.

```python
assert rearange_string("aab")==('aba')
assert rearange_string("aabb")==('abab')
assert rearange_string("abccdd")==('cdabcd')
```

Call:

```python
rearange_string('s')
```

In contract? (IN / OUT / UNSURE):

## Item 46

Write a function to find three closest elements from three sorted arrays.

```python
assert find_closet([1, 4, 10],[2, 15, 20],[10, 12],3,3,2) == (10, 15, 10)
assert find_closet([20, 24, 100],[2, 19, 22, 79, 800],[10, 12, 23, 24, 119],3,5,5) == (24, 22, 23)
assert find_closet([2, 5, 11],[3, 16, 21],[11, 13],3,3,2) == (11, 16, 11)
```

Call:

```python
find_closet([1, 4, 10], [1, 2, 2, 15], [10, 12], 3, 4, 2)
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
right_angle_triangle(1, 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 48

```python
def monotonic(l: list):
    """Return True is list elements are monotonically increasing or decreasing.
    """
```

```python
assert monotonic([1, 2, 4, 20]) == True
assert monotonic([1, 20, 4, 10]) == False
assert monotonic([4, 1, 0, -10]) == True
```

Call:

```python
monotonic([4, 1, 1, -10])
```

In contract? (IN / OUT / UNSURE):

## Item 49

Write a python function to find the maximum element in a sorted and rotated array.

```python
assert find_Max([2,3,5,6,9],0,4) == 9
assert find_Max([3,4,5,2,1],0,4) == 5
assert find_Max([1,2,3],0,2) == 3
```

Call:

```python
find_Max([4, 2, 3, 5, 6, 9], 1, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 50

```python
def count_upper(s):
    """
    Given a string s, count the number of uppercase vowels in even indices.
    """
```

```python
assert count_upper('aBCdEf') == 1
assert count_upper('abcdefg') == 0
assert count_upper('dBBE') == 0
```

Call:

```python
count_upper('DBUCdEf')
```

In contract? (IN / OUT / UNSURE):

## Item 51

Write a function to count the number of occurence of the string 'std' in a given string.

```python
assert count_occurance("letstdlenstdporstd") == 3
assert count_occurance("truststdsolensporsd") == 1
assert count_occurance("makestdsostdworthit") == 2
assert count_occurance("stds") == 1
assert count_occurance("") == 0
```

Call:

```python
count_occurance('tddlenstdptrsodstds')
```

In contract? (IN / OUT / UNSURE):

## Item 52

Write a python function to count hexadecimal numbers for a given range.

```python
assert count_Hexadecimal(10,15) == 6
assert count_Hexadecimal(2,4) == 0
assert count_Hexadecimal(15,16) == 1
```

Call:

```python
count_Hexadecimal(7, 27)
```

In contract? (IN / OUT / UNSURE):

## Item 53

Write a function to check if the given expression is balanced or not. https://www.geeksforgeeks.org/check-for-balanced-parentheses-in-an-expression/

```python
assert check_expression("{()}[{}]") == True
assert check_expression("{()}[{]") == False
assert check_expression("{()}[{}][]({})") == True
```

Call:

```python
check_expression('(()}{[[{{]')
```

In contract? (IN / OUT / UNSURE):

## Item 54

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
numerical_letter_grade([3, 2, 4.0, 0.85, 4.0])
```

In contract? (IN / OUT / UNSURE):

## Item 55

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[3, 2], [3, 2, 3], [13, 23, 12]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 56

Write a python function to check whether the hexadecimal number is even or odd.

```python
assert even_or_odd("AB3454D") =="Odd"
assert even_or_odd("ABC") == "Even"
assert even_or_odd("AAD") == "Odd"
```

Call:

```python
even_or_odd('0J2M')
```

In contract? (IN / OUT / UNSURE):

## Item 57

Write a function to check whether a given string has a capital letter, a lower case letter, a number and specified length using lambda function.

```python
assert check_string('python')==['String must have 1 upper case character.', 'String must have 1 number.', 'String length should be atleast 8.']
assert check_string('123python')==['String must have 1 upper case character.']
assert check_string('123Python')==['Valid string.']
```

Call:

```python
check_string('8Z9Sa3s')
```

In contract? (IN / OUT / UNSURE):

## Item 58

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
right_angle_triangle(1, 3, 3)
```

In contract? (IN / OUT / UNSURE):

## Item 59

Write a python function to count the number of rotations required to generate a sorted array.

```python
assert count_Rotation([3,2,1],3) == 1
assert count_Rotation([4,5,1,2,3],5) == 2
assert count_Rotation([7,8,9,1,2,3],6) == 3
```

Call:

```python
count_Rotation([2, 2, 2, 3], 4)
```

In contract? (IN / OUT / UNSURE):

## Item 60

Write a python function to find gcd of two positive integers.

```python
assert gcd(12, 17) == 1
assert gcd(4,6) == 2
assert gcd(2,9) == 1
```

Call:

```python
gcd(4, 2)
```

In contract? (IN / OUT / UNSURE):
