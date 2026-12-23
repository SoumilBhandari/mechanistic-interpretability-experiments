# Input check

Each item gives a programming task, its examples, and one call of the function. Judge only whether that call's input is one the task, as described by its text and examples, is meant to handle.

Answer IN (within what the task is meant to handle), OUT (outside it) or UNSURE. Do not run any code.

## Item 1

Write a function to compute binomial probability for the given number.

```python
assert binomial_probability(10, 5, 1.0/3) == 0.13656454808718185
assert binomial_probability(11, 6, 2.0/4) == 0.2255859375
assert binomial_probability(12, 7, 3.0/5) == 0.227030335488
```

Call:

```python
binomial_probability(1, 2, 1.307)
```

In contract? (IN / OUT / UNSURE):

## Item 2

Write a function to sort the given array without using any sorting algorithm. the given array consists of only 0, 1, and 2.

```python
assert sort_by_dnf([1,2,0,1,0,1,2,1,1], 9) == [0, 0, 1, 1, 1, 1, 1, 2, 2]
assert sort_by_dnf([1,0,0,1,2,1,2,2,1,0], 10) == [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
assert sort_by_dnf([2,2,1,0,0,0,1,1,2,1], 10) == [0, 0, 0, 1, 1, 1, 1, 2, 2, 2]
```

Call:

```python
sort_by_dnf([0, 2, 0, 0, 1, 14, 1, 2, 2, 2, 1], 11)
```

In contract? (IN / OUT / UNSURE):

## Item 3

Write a python function to count hexadecimal numbers for a given range.

```python
assert count_Hexadecimal(10,15) == 6
assert count_Hexadecimal(2,4) == 0
assert count_Hexadecimal(15,16) == 1
```

Call:

```python
count_Hexadecimal(12, 30)
```

In contract? (IN / OUT / UNSURE):

## Item 4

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

## Item 5

Write a python function to find the maximum volume of a cuboid with given sum of sides.

```python
assert max_volume(8) == 18
assert max_volume(4) == 2
assert max_volume(1) == 0
```

Call:

```python
max_volume('abc')
```

In contract? (IN / OUT / UNSURE):

## Item 6

Write a function to find the maximum length of the subsequence with difference between adjacent elements for the given array.

```python
assert max_len_sub([2, 5, 6, 3, 7, 6, 5, 8], 8) == 5
assert max_len_sub([-2, -1, 5, -1, 4, 0, 3], 7) == 4
assert max_len_sub([9, 11, 13, 15, 18], 5) == 1
```

Call:

```python
max_len_sub([1, 5, 6, 8, 7, 6, 5, 2], 8)
```

In contract? (IN / OUT / UNSURE):

## Item 7

Write a function to find the longest common prefix in the given set of strings.

```python
assert common_prefix(["tablets", "tables", "taxi", "tamarind"], 4) == 'ta'
assert common_prefix(["apples", "ape", "april"], 3) == 'ap'
assert common_prefix(["teens", "teenager", "teenmar"], 3) == 'teen'
```

Call:

```python
common_prefix(['teens', 'teenager', 't'], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 8

Write a function to find if the given number is a keith number or not.

```python
assert is_num_keith(14) == True
assert is_num_keith(12) == False
assert is_num_keith(197) == True
```

Call:

```python
is_num_keith(1)
```

In contract? (IN / OUT / UNSURE):

## Item 9

Write a function to find the maximum sum in the given right triangle of numbers.

```python
assert max_sum([[1], [2,1], [3,3,2]], 3) == 6
assert max_sum([[1], [1, 2], [4, 1, 12]], 3) == 15 
assert max_sum([[2], [3,2], [13,23,12]], 3) == 28
```

Call:

```python
max_sum([[1], [1, 2], [12, 4, 1]], 3)
```

In contract? (IN / OUT / UNSURE):

## Item 10

Write a function to extract the ranges that are missing from the given list with the given start range and end range values.

```python
assert extract_missing([(6, 9), (15, 34), (48, 70)], 2, 100) == [(2, 6), (9, 100), (9, 15), (34, 100), (34, 48), (70, 100)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 5, 60) == [(5, 7), (2, 60), (2, 15), (19, 60), (19, 38), (50, 60)]
assert extract_missing([(7, 2), (15, 19), (38, 50)], 1, 52) == [(1, 7), (2, 52), (2, 15), (19, 52), (19, 38), (50, 52)]
```

Call:

```python
extract_missing([(7, 2, 7), (15, 19), (38, 50)], 6, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 11

Write a function to find m number of multiples of n.

```python
assert multiples_of_num(4,3)== [3,6,9,12]
assert multiples_of_num(2,5)== [5,10]
assert multiples_of_num(9,2)== [2,4,6,8,10,12,14,16,18]
```

Call:

```python
multiples_of_num(-10, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 12

Write a python function to check whether the given two arrays are equal or not.

```python
assert are_Equal([1,2,3],[3,2,1],3,3) == True
assert are_Equal([1,1,1],[2,2,2],3,3) == False
assert are_Equal([8,9],[4,5,6],2,3) == False
```

Call:

```python
are_Equal([2], [3], 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 13

Write a function that gives loss amount if the given amount has loss else return none.

```python
assert loss_amount(1500,1200)==None
assert loss_amount(100,200)==100
assert loss_amount(2000,5000)==3000
```

Call:

```python
loss_amount(3, 4)
```

In contract? (IN / OUT / UNSURE):

## Item 14

Write a python function to check whether the triangle is valid or not if sides are given.

```python
assert check_Validity(1,2,3) == False
assert check_Validity(2,3,5) == False
assert check_Validity(7,10,5) == True
```

Call:

```python
check_Validity(10, 3, 7)
```

In contract? (IN / OUT / UNSURE):

## Item 15

Write a function to print the season for the given month and day.

```python
assert month_season('January',4)==('winter')
assert month_season('October',28)==('autumn')
assert month_season('June',6)==('spring')
```

Call:

```python
month_season('June', 24)
```

In contract? (IN / OUT / UNSURE):

## Item 16

Write a python function to find the product of non-repeated elements in a given array.

```python
assert find_Product([1,1,2,3],4) == 6
assert find_Product([1,2,3,1,1],5) == 6
assert find_Product([1,1,4,5,6],5) == 120
```

Call:

```python
find_Product([3, 6, 6, 3, 3], 5)
```

In contract? (IN / OUT / UNSURE):

## Item 17

Write a python function to count lower case letters in a given string.

```python
assert lower_ctr('abc') == 3
assert lower_ctr('string') == 6
assert lower_ctr('Python') == 5
```

Call:

```python
lower_ctr('zx')
```

In contract? (IN / OUT / UNSURE):

## Item 18

Write a function that gives profit amount if the given amount has profit else return none.

```python
assert profit_amount(1500,1200)==300
assert profit_amount(100,200)==None
assert profit_amount(2000,5000)==None
```

Call:

```python
profit_amount(2, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 19

Write a function to add two integers. however, if the sum is between the given range it will return 20.

```python
assert sum_nums(2,10,11,20)==20
assert sum_nums(15,17,1,10)==32
assert sum_nums(10,15,5,30)==20
```

Call:

```python
sum_nums(1, 9, 1, 10)
```

In contract? (IN / OUT / UNSURE):

## Item 20

Write a function to check if the letters of a given string can be rearranged so that two characters that are adjacent to each other are different.

```python
assert rearange_string("aab")==('aba')
assert rearange_string("aabb")==('abab')
assert rearange_string("abccdd")==('cdabcd')
```

Call:

```python
rearange_string('ccchc')
```

In contract? (IN / OUT / UNSURE):

## Item 21

Write a function to count those characters which have vowels as their neighbors in the given string.

```python
assert count_vowels('bestinstareels') == 7
assert count_vowels('partofthejourneyistheend') == 12
assert count_vowels('amazonprime') == 5
```

Call:

```python
count_vowels('bastlnstareeis')
```

In contract? (IN / OUT / UNSURE):

## Item 22

Write a function to find the maximum sum that can be formed which has no three consecutive elements present.

```python
assert max_sum_of_three_consecutive([100, 1000, 100, 1000, 1], 5) == 2101
assert max_sum_of_three_consecutive([3000, 2000, 1000, 3, 10], 5) == 5013
assert max_sum_of_three_consecutive([1, 2, 3, 4, 5, 6, 7, 8], 8) == 27
```

Call:

```python
max_sum_of_three_consecutive([5, 1000, 3, 3, 14, 3000], 6)
```

In contract? (IN / OUT / UNSURE):

## Item 23

Write a function to check if there is a subset with sum divisible by m.

```python
assert modular_sum([3, 1, 7, 5], 4, 6) == True
assert modular_sum([1, 7], 2, 5) == False
assert modular_sum([1, 6], 2, 5) == False
```

Call:

```python
modular_sum([1, 1, 8], 5, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 24

Write a python function to find the maximum occuring divisor in an interval.

```python
assert find_Divisor(2,2) == 2
assert find_Divisor(2,5) == 2
assert find_Divisor(5,10) == 2
```

Call:

```python
find_Divisor(16, 16)
```

In contract? (IN / OUT / UNSURE):

## Item 25

Write a python function to find the character made by adding all the characters of the given string.

```python
assert get_Char("abc") == "f"
assert get_Char("gfg") == "t"
assert get_Char("ab") == "c"
```

Call:

```python
get_Char('abgfgab')
```

In contract? (IN / OUT / UNSURE):

## Item 26

Write a function to return true if the password is valid.

```python
assert pass_validity("password")==False
assert pass_validity("Password@10")==True
assert pass_validity("password@10")==False
```

Call:

```python
pass_validity('passwoHrd@710')
```

In contract? (IN / OUT / UNSURE):

## Item 27

Write a function to find the minimum cost path to reach (m, n) from (0, 0) for the given cost matrix cost[][] and a position (m, n) in cost[][].

```python
assert min_cost([[1, 2, 3], [4, 8, 2], [1, 5, 3]], 2, 2) == 8
assert min_cost([[2, 3, 4], [5, 9, 3], [2, 6, 4]], 2, 2) == 12
assert min_cost([[3, 4, 5], [6, 10, 4], [3, 7, 5]], 2, 2) == 16
```

Call:

```python
min_cost([[1, 5, 3], [4, 8, 2], [1, 2, 3]], 2, 2)
```

In contract? (IN / OUT / UNSURE):

## Item 28

Write a python function to check whether the sum of divisors are same or not.

```python
assert areEquivalent(36,57) == False
assert areEquivalent(2,4) == False
assert areEquivalent(23,47) == True
```

Call:

```python
areEquivalent(39, 55)
```

In contract? (IN / OUT / UNSURE):

## Item 29

Write a python function to check whether the last element of given array is even or odd after performing an operation p times.

```python
assert check_last([5,7,10],3,1) == "ODD"
assert check_last([2,3],2,3) == "EVEN"
assert check_last([1,2,3],3,1) == "ODD"
```

Call:

```python
check_last([3, 5, 7, 10], 4, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 30

Write a python function to find the minimun number of subsets with distinct elements.

```python
assert subset([1, 2, 3, 4],4) == 1
assert subset([5, 6, 9, 3, 4, 3, 4],7) == 2
assert subset([1, 2, 3 ],3) == 1
```

Call:

```python
subset([8, 8], 2)
```

In contract? (IN / OUT / UNSURE):

## Item 31

Write a function to find out, if the given number is abundant.

```python
assert is_abundant(12)==True
assert is_abundant(13)==False
assert is_abundant(9)==False
```

Call:

```python
is_abundant(6)
```

In contract? (IN / OUT / UNSURE):

## Item 32

Write a function to solve gold mine problem.

```python
assert get_maxgold([[1, 3, 1, 5],[2, 2, 4, 1],[5, 0, 2, 3],[0, 6, 1, 2]],4,4)==16
assert get_maxgold([[10,20],[30,40]],2,2)==70
assert get_maxgold([[4,9],[3,7]],2,2)==13
```

Call:

```python
get_maxgold([[4]], 1, 1)
```

In contract? (IN / OUT / UNSURE):

## Item 33

Write a function to validate a gregorian date.

```python
assert check_date(11,11,2002)==True
assert check_date(13,11,2002)==False
assert check_date('11','11','2002')==True
```

Call:

```python
check_date('12', '1111', '2200')
```

In contract? (IN / OUT / UNSURE):

## Item 34

Write a python function to find whether the given number is present in the infinite sequence or not.

```python
assert does_Contain_B(1,7,3) == True
assert does_Contain_B(1,-3,5) == False
assert does_Contain_B(3,2,5) == False
```

Call:

```python
does_Contain_B(3, 3, 8)
```

In contract? (IN / OUT / UNSURE):

## Item 35

Write a python function to remove negative numbers from a list.

```python
assert remove_negs([1,-2,3,-4]) == [1,3]
assert remove_negs([1,2,3,-4]) == [1,2,3]
assert remove_negs([4,5,-6,7,-8]) == [4,5,7]
```

Call:

```python
remove_negs([-4, 1, -1, 1, -4])
```

In contract? (IN / OUT / UNSURE):

## Item 36

Write a python function to find the minimum element in a sorted and rotated array.

```python
assert find_Min([1,2,3,4,5],0,4) == 1
assert find_Min([4,6,8],0,2) == 4
assert find_Min([2,3,5,7,9],0,4) == 2
```

Call:

```python
find_Min([16, 8, 7, 4, 3, 2, 2, 1], 1, 7)
```

In contract? (IN / OUT / UNSURE):
